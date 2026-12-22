"""Tests for app/tools/safety.py — unsafe scripts MUST be blocked, ML scripts MUST pass."""

import pytest
from app.tools.safety import check_code_safety


@pytest.mark.parametrize(
    "bad_code",
    [
        "import os\nos.system('rm -rf /')",
        "import subprocess\nsubprocess.run(['ls'])",
        "import socket\ns = socket.socket()",
        "import requests\nrequests.get('https://example.com')",
        "import urllib.request\nurllib.request.urlopen('http://x')",
        "import shutil\nshutil.rmtree('/tmp/foo')",
        "x = __import__('os')",
        "eval('1+1')",
        "exec('print(1)')",
        "import os\nkey = os.environ['ANTHROPIC_API_KEY']",
        "import os\nkey = os.getenv('SECRET')",
        "f = open('/etc/passwd', 'r')",
        'f = open("/etc/shadow", "r")',
        "from subprocess import Popen",
        "import httpx\nhttpx.get('https://example.com')",
        "f = open('/data/input.csv', 'w')",
        "f = open('/work/../etc/passwd', 'r')",
    ],
)
def test_blocks_dangerous_code(bad_code):
    res = check_code_safety(bad_code)
    assert res["safe"] is False, f"Expected unsafe code to be blocked: {bad_code}"
    assert len(res["reasons"]) >= 1


@pytest.mark.parametrize(
    "good_code",
    [
        "import pandas as pd\ndf = pd.read_csv('/data/input.csv')\ndf.to_csv('/work/out.csv', index=False)",
        "import numpy as np\nfrom sklearn.ensemble import RandomForestClassifier\nclf = RandomForestClassifier(random_state=42)",
        "import json\nwith open('/work/metrics.json', 'w') as f:\n    json.dump({'auc': 0.85}, f)",
        "from sklearn.model_selection import train_test_split\nX_tr, X_te = train_test_split([1,2,3,4], random_state=42)",
        "import joblib\njoblib.dump({'a': 1}, '/work/model.joblib')",
    ],
)
def test_allows_safe_ds_code(good_code):
    res = check_code_safety(good_code)
    assert res["safe"] is True, f"Expected safe DS code to pass: {res}"
    assert res["reasons"] == []


def test_blocks_empty_script():
    res = check_code_safety("   ")
    assert res["safe"] is False
