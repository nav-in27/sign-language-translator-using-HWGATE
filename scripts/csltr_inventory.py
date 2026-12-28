"""Inventory public Kaggle file metadata. Never interpret English filenames as glosses."""

import requests, json
from pathlib import Path


def inventory():
    dest = Path("data/csltr")
    dest.mkdir(exist_ok=True)
    params = {"pageSize": 1000}
    files = {}
    with requests.Session() as session:
        for _ in range(150):
            response = session.get(
                "https://www.kaggle.com/api/v1/datasets/list/drblack00/isl-csltr-indian-sign-language-dataset",
                params=params,
                timeout=30,
            )
            response.raise_for_status()
            data = response.json()
            for row in data["datasetFiles"]:
                files[row["name"]] = row.get("totalBytes")
            token = data.get("nextPageToken")
            print(len(files), ascii(list(files)[-1]), flush=True)
            (dest / "inventory.json").write_text(json.dumps(files, indent=1))
            if not token:
                break
            params["pageToken"] = token


if __name__ == "__main__":
    inventory()
