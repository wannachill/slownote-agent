"""本地传输契约：确认凭证只在受信后端签发，模型和只读 client 不持有。"""

import hashlib
import hmac


def write_grant(secret: bytes, draft_version: str) -> str:
    return hmac.new(secret, draft_version.encode("ascii"), hashlib.sha256).hexdigest()
