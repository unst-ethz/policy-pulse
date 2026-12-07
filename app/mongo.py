"""MongoDB connection, shared by the SC pipeline (notebooks/Simon/sc) and the SC page.

Settings come from the environment or `.env` (the names of the planned central database):
`MONGODB_URI` and `MONGODB_DATABASE`. Without them, the local database is used:

    docker run -d --name policy-pulse-mongo --restart unless-stopped \\
        -p 127.0.0.1:27017:27017 -v policy-pulse-mongo-data:/data/db \\
        -v policy-pulse-mongo-config:/data/configdb mongodb/mongodb-atlas-local:8.0.15

The named volumes keep the data when the container is removed. Back it up with
`docker exec policy-pulse-mongo mongodump --archive --gzip --db policy_pulse > backup.archive.gz`.

To use the central database, set the two variables. Nothing else changes.
"""

import os
from functools import cache

from dotenv import find_dotenv, load_dotenv
from pymongo import MongoClient
from pymongo.database import Database

LOCAL_URI = "mongodb://localhost:27017/?directConnection=true"
LOCAL_DATABASE = "policy_pulse"


@cache
def mongo_db() -> Database:
    """Returns the database (one client per process)."""
    load_dotenv(find_dotenv(usecwd=True))
    uri = os.environ.get("MONGODB_URI", LOCAL_URI)
    client = MongoClient(uri, tz_aware=True, appname="policy-pulse", serverSelectionTimeoutMS=5000)
    return client[os.environ.get("MONGODB_DATABASE", LOCAL_DATABASE)]
