# ImgLint

ImgLint is a FastAPI service that checks catalog photos. It uses MediaPipe and OpenCV to evaluate person presence, background, contrast, glare and shadows, occlusion, anatomy, and hand placement. The API returns an overall verdict and a result for each check.

## Run locally

Run from this directory with Python 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

Open the [API docs](http://localhost:8002/docs) on port `8002`.

### Reload rules while the server is running

Enable hot reload at startup with `VZ_HOT_RELOAD_ENABLED=true python main.py`.
The server checks `thresholds.yaml` beside `main.py` every five seconds. Write
changes to a temporary file in the same directory, then rename it over
`thresholds.yaml` so the server reads the complete file.

If the file goes missing or a change is rejected, validation continues with the
last working rules. The next valid update takes effect automatically. Check
`ruleset_checksum` in `GET /config` and in validation responses to identify the
active rules. Hot reload is off by default.

## Validate a catalog photo

![Synthetic catalog photo of a person standing against a light background](examples/catalog.jpg)

Upload the sample JPEG in the multipart `image` field.

```bash
curl --fail-with-body --form 'image=@examples/catalog.jpg;type=image/jpeg' \
  http://127.0.0.1:8002/validate
```

```json
{
  "status": "Invalid",
  "background": {
    "status": "Valid"
  },
  "occlusion": {
    "status": "Invalid"
  },
  "presence": {
    "status": "Valid"
  },
  "hands_in_pocket": {
    "status": "Invalid"
  }
}
```

The top-level `status` is the overall verdict. Each check has its own `status` and can include measurements. A critical check with status `Invalid` makes the overall verdict `Invalid`. The timestamp, IDs, and processing time vary by request. [Full response](examples/catalog-response.json)

## Tests

Keep the server running on port `8002`. Run the tests from this directory in the same virtual environment.

```bash
python -m pytest
```
