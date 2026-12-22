from typing import Optional
from urllib.parse import quote, urlsplit, urlunsplit

PASSWORD_MASK = '***'


def _split_netloc(netloc: str):
    '''Splits a netloc into (raw user, raw password or None, host[:port]). User and password stay percent-encoded.'''
    userinfo, sep, hostport = netloc.rpartition('@')
    if not sep:
        return None, None, netloc
    user, colon, password = userinfo.partition(':')
    return user, (password if colon else None), hostport


def with_credentials(uri: str, username: Optional[str] = None, password: Optional[str] = None) -> str:
    '''Returns the uri with the given credentials inserted (percent-encoded). Credentials already present in the uri are kept unless overridden.
    Empty strings are treated as not set (e.g. empty env vars must not wipe credentials embedded in the uri).'''
    username = username or None
    password = password or None
    if username is None and password is None:
        return uri
    parts = urlsplit(uri)
    if not parts.scheme or not parts.netloc:
        raise ValueError('username / password can only be used with network URIs (e.g. rtsp://host/path)')
    raw_user, raw_password, hostport = _split_netloc(parts.netloc)
    user = quote(username, safe='') if username is not None else (raw_user or '')
    pw = quote(password, safe='') if password is not None else raw_password
    userinfo = user if pw is None else f'{user}:{pw}'
    return urlunsplit(parts._replace(netloc=f'{userinfo}@{hostport}'))


def mask_password(uri: str) -> str:
    '''Returns the uri with the password (if any) replaced by a mask, suitable for logging'''
    parts = urlsplit(uri)
    raw_user, raw_password, hostport = _split_netloc(parts.netloc)
    if raw_password is None:
        return uri
    return urlunsplit(parts._replace(netloc=f'{raw_user}:{PASSWORD_MASK}@{hostport}'))
