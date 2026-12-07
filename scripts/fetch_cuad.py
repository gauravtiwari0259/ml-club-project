import urllib.request
import zipfile
import json
import os

url = "https://zenodo.org/records/4595826/files/CUAD_v1.zip"
zip_path = "data/CUAD_v1.zip"

if not os.path.exists(zip_path):
    print("Downloading CUAD_v1.zip...")
    urllib.request.urlretrieve(url, zip_path)
    print("Download complete!")

with zipfile.ZipFile(zip_path, "r") as z:
    with z.open("CUAD_v1/CUAD_v1.json") as f:
        cuad = json.load(f)

first_doc = cuad["data"][0]
first_qa = first_doc["paragraphs"][0]["qas"][0]
print("Total contracts:", len(cuad["data"]))
print("Sample question:", first_qa["question"])
print("Sample answer:", first_qa["answers"][0]["text"])