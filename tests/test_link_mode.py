import json

import pytest
from fastapi.testclient import TestClient

from api.main import app
from ytrag import link_mode as mode

VID1 = "9hE5-98ZeCg"
VID2 = "w4D6Vw8_VT0"
PLAYLIST = "PLzS0Zfd2JdmVMm7f"


@pytest.fixture(autouse=True)
def clear_transcripts():
    mode._CACHE.clear()
    yield
    mode._CACHE.clear()


@pytest.mark.parametrize(
    "url, expected",
    [
        (f"https://youtu.be/{VID1}?t=1", ("video", VID1)),
        (f"https://www.youtube.com/watch?v={VID1}&list={PLAYLIST}", ("video", VID1)),
        (f"https://m.youtube.com/shorts/{VID1}", ("video", VID1)),
        (f"https://www.youtube.com/playlist?list={PLAYLIST}", ("playlist", PLAYLIST)),
    ],
)
def test_parse_youtube_links(url, expected):
    assert mode.parse_link(url) == expected


@pytest.mark.parametrize(
    "value",
    [
        f"https://www.youtube.com.evil.example/watch?v={VID1}",
        f"https://www.youtube.com@evil.example/watch?v={VID1}",
        "https://127.0.0.1/",
        "https://youtube.com/watch?v=wrong",
        f"http://youtu.be/{VID1}",
    ],
)
def test_invalid_links(value):
    with pytest.raises(mode.LinkError) as error:
        mode.parse_link(value)
    assert error.value.status == 422


def test_gemini_uses_clip_offsets(monkeypatch):
    def mock_gemini(parts, schema):
        assert (
            parts[0]["fileData"]["fileUri"] == f"https://www.youtube.com/watch?v={VID1}"
        )
        assert parts[0]["videoMetadata"] == {"startOffset": "240s", "endOffset": "260s"}
        assert schema["items"]["required"] == ["start", "text"]
        return json.dumps([{"start": 7, "text": "A sentence."}])

    monkeypatch.setattr(mode, "_gemini", mock_gemini)
    assert mode._transcript_window(VID1, 240, 260) == [
        {"start_sec": 247, "text": "A sentence."}
    ]


def test_gemini_rejects_out_of_range_timestamp(monkeypatch):
    monkeypatch.setattr(mode, "_gemini", lambda *_: '[{"start":20,"text":"invalid"}]')
    with pytest.raises(mode.LinkError, match="invalid timestamped transcript"):
        mode._transcript_window(VID1, 240, 260)


def test_playlist_and_video_flow_through_api(monkeypatch):
    monkeypatch.setenv("YTRAG_ENABLE_LINK_MODE", "1")
    monkeypatch.setenv("YTRAG_LINK_ACCESS_CODE", "demo-access")
    monkeypatch.setattr(mode.config, "GEMINI_API_KEY", "test-key")

    def extract(url, playlist):
        if playlist:
            return [
                {"id": VID1, "title": "First", "duration": 250},
                {"id": VID2, "title": "Second"},
                {"id": VID1, "title": "Duplicate"},
                {"id": "aaaaaaaaaaa", "availability": "private"},
            ]
        vid = url.split("=")[-1]
        return {"id": vid, "title": vid, "duration": 250 if vid == VID1 else 4}

    monkeypatch.setattr(mode, "_extract", extract)
    calls = []

    def window(vid, start, end):
        calls.append((vid, start, end))
        return [{"start_sec": start, "text": f"Transcript segment from {vid}"}]

    monkeypatch.setattr(mode, "_transcript_window", window)

    def gemini(parts):
        assert VID1 in parts[0]["text"] and VID2 not in parts[0]["text"]
        return "This is supported [1]."

    monkeypatch.setattr(mode, "_gemini", gemini)
    client = TestClient(app, client=("link-test", 5000))
    headers = {"X-Link-Access-Code": "demo-access"}
    url = f"https://www.youtube.com/playlist?list={PLAYLIST}"
    assert client.post("/link/resolve", json={"url": url}).status_code == 403
    group = client.post("/link/resolve", json={"url": url}, headers=headers)
    assert group.status_code == 200, group.text
    assert group.json() == {
        "videos": [
            {"video_id": VID1, "title": "First", "duration": 250},
            {"video_id": VID2, "title": "Second"},
        ],
        "skipped": 1,
    }
    video = client.post(
        "/link/resolve", json={"url": f"https://youtu.be/{VID1}"}, headers=headers
    )
    assert [v["video_id"] for v in video.json()["videos"]] == [VID1]
    for vid, offset, expected in [
        (VID1, 0, 240),
        (VID1, 240, None),
        (VID1, 0, None),
        (VID2, 0, None),
    ]:
        response = client.post(
            "/link/transcript",
            json={"video_id": vid, "start_sec": offset},
            headers=headers,
        )
        assert response.status_code == 200, response.text
        assert response.json()["next_start"] == expected
    query = client.post(
        "/link/ask",
        json={"question": "What happened?", "video_ids": [VID1]},
        headers=headers,
    )
    assert query.json()["citations"][0]["video_id"] == VID1
    assert query.json()["citations"][0]["start_sec"] == 0
    assert calls == [(VID1, 0, 240), (VID1, 240, 250), (VID2, 0, 4)]
    assert "Use your own YouTube video or playlist" in client.get("/").text


def test_large_playlist_refuses_instead_of_truncating(monkeypatch):
    monkeypatch.setattr(
        mode, "_youtube_api", lambda *_: {"nextPageToken": "additional-results"}
    )
    with pytest.raises(mode.LinkError, match="playlists of up to"):
        mode._api_metadata("test-only", True, PLAYLIST)


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("YTRAG_ENABLE_LINK_MODE", raising=False)
    client = TestClient(app)
    assert client.get("/link/status").json()["enabled"] is False
    assert (
        client.post(
            "/link/resolve", json={"url": f"https://youtu.be/{VID1}"}
        ).status_code
        == 404
    )


def test_manual_duration_for_single_video_when_metadata_unavailable(monkeypatch):
    def blocked(*_args, **_kwargs):
        raise mode.LinkError(502, "metadata unavailable")

    monkeypatch.setattr(mode, "_extract", blocked)
    monkeypatch.setattr(
        mode,
        "_transcript_window",
        lambda vid, start, end: [
            {"start_sec": start, "text": f"First speech from {vid}, ending at {end}"},
        ],
    )
    with pytest.raises(mode.LinkError, match="enter its exact duration"):
        mode.transcript(VID1)
    result = mode.transcript(VID1, duration_hint=149)
    assert result["next_start"] is None and result["duration"] == 149
    assert result["segments"][0]["start_sec"] == 0
    assert mode.transcript(VID1, duration_hint=151)["duration"] == 151


def test_public_link_resolves_without_code(monkeypatch):
    monkeypatch.setenv("YTRAG_ENABLE_LINK_MODE", "1")
    monkeypatch.delenv("YTRAG_LINK_ACCESS_CODE", raising=False)
    monkeypatch.setattr(mode.config, "GEMINI_API_KEY", "test-key")
    client = TestClient(app, client=("public-link-test", 5050))
    assert client.get("/link/status").json()["requires_access_code"] is False
    r = client.post("/link/resolve", json={"url": f"https://youtu.be/{VID1}"})
    assert r.status_code == 200
    assert r.json()["videos"][0]["video_id"] == VID1
    monkeypatch.setenv("YTRAG_LINK_ACCESS_CODE", "owner-access")
    assert client.get("/link/status").json()["requires_access_code"] is True
    assert (
        client.post(
            "/link/resolve", json={"url": f"https://youtu.be/{VID1}"}
        ).status_code
        == 403
    )
