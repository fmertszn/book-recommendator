import gzip
import json

with gzip.open("data/goodreads_interactions_fantasy_paranormal.json.gz", "rt", encoding="utf-8") as f:
    for i, line in enumerate(f):
        record = json.loads(line)
        if i >= 5:
            break
        print(record)
        print(type(record["rating"]))