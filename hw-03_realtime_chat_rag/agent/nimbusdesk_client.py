from http.client import RemoteDisconnected
import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from fastapi import HTTPException

from agent.execution import io_timeout


def domain_get(path, authorization=None, missing_detail=None):
    return domain_request(path, authorization, missing_detail)


def domain_request(path, authorization=None, missing_detail=None, *, method="GET", body=None):
    url = os.environ["NIMBUS_DOMAIN_URL"].rstrip("/") + path
    headers = {"Authorization": authorization} if authorization else {}
    data = json.dumps(body).encode() if body is not None else None
    if data is not None:
        headers["Content-Type"] = "application/json"
    try:
        request = Request(url, data=data, headers=headers, method=method)
        with urlopen(request, timeout=io_timeout(3)) as response:
            return None if response.status == 204 else json.load(response)
    except HTTPError as error:
        if error.code == 401:
            raise HTTPException(
                401, "invalid bearer token", headers={"WWW-Authenticate": "Bearer"}
            ) from error
        if error.code == 404 and missing_detail:
            raise HTTPException(404, missing_detail) from error
        if error.code == 409:
            raise HTTPException(409, "proposal superseded") from error
        raise HTTPException(503, "NimbusDesk unavailable") from error
    except (RemoteDisconnected, URLError, TimeoutError) as error:
        raise HTTPException(503, "NimbusDesk unavailable") from error
