"""Validate the published source identities as historical fixtures, never as v2."""
from contextlib import contextmanager
from unittest.mock import patch
RUN='41c88169ec2e36cd8da4fc86e8ca58ef6f33e12c4a80c3d40e0b715f078ed17e'
BODY='f5aca84975c2a17cd387f94ee5c972fd67f945c6fc829324e2265a8b558fca15'

@contextmanager
def published():
    from clinic import adviser,approach
    with patch.object(adviser,'files',return_value=dict(adviser.files(),map=RUN)), \
         patch.object(approach,'files',return_value=dict(approach.files(),specialist_map=RUN,body=BODY)):
        yield
