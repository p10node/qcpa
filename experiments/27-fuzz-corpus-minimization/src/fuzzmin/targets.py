"""Pure-Python fuzz targets from the standard library (traceable with sys.settrace), each with a few
valid starting seeds and a token dictionary for AFL-style mutations. Every target swallows the
exceptions a fuzzer would treat as ordinary rejections; only the executed code path matters here."""
from __future__ import annotations
import configparser
import email.parser
import html.parser
import re
import tomllib
import urllib.parse
import warnings
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Target:
    name: str
    run: Callable[[bytes], None]
    modules: list[str]                  # module names whose source files are traced
    seeds: list[bytes]
    tokens: list[bytes] = field(default_factory=list)


def _toml(data: bytes) -> None:
    try:
        tomllib.loads(data.decode("utf-8", "replace"))
    except (tomllib.TOMLDecodeError, ValueError, RecursionError, IndexError, TypeError, KeyError):
        pass


def _ini(data: bytes) -> None:
    cp = configparser.ConfigParser(interpolation=configparser.ExtendedInterpolation())
    try:
        cp.read_string(data.decode("utf-8", "replace"))
        for s in cp.sections():
            for k in cp[s]:
                try:
                    cp[s][k]
                except (configparser.Error, ValueError):
                    pass
    except (configparser.Error, ValueError, RecursionError, IndexError, TypeError, KeyError):
        pass


class _HP(html.parser.HTMLParser):
    def handle_starttag(self, tag, attrs):
        self.n = getattr(self, "n", 0) + 1


def _html(data: bytes) -> None:
    p = _HP(convert_charrefs=True)
    try:
        p.feed(data.decode("utf-8", "replace")); p.close()
    except (AssertionError, ValueError, RecursionError, IndexError, TypeError, KeyError):
        pass


def _regex(data: bytes) -> None:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pat = re.compile(data.decode("utf-8", "replace"))
        pat.search("the quick brown fox 123 <a@b.c> jumps\nover 2026-09-24")
    except (re.error, OverflowError, RecursionError, ValueError, TypeError, IndexError, KeyError, MemoryError):
        pass


def _email(data: bytes) -> None:
    try:
        msg = email.parser.Parser().parsestr(data.decode("utf-8", "replace"))
        for k in ("From", "To", "Date", "Content-Type", "Subject"):
            _ = msg.get(k)
        list(msg.walk()); msg.get_payload()
        msg.get_params(); msg.get_content_charset()
    except (Exception, RecursionError):
        pass


def _url(data: bytes) -> None:
    try:
        s = data.decode("utf-8", "replace")
        r = urllib.parse.urlsplit(s); urllib.parse.urlunsplit(r)
        urllib.parse.parse_qs(r.query, keep_blank_values=True)
        urllib.parse.urljoin("http://example.com/a/b/c", s)
        urllib.parse.unquote_plus(s); urllib.parse.quote(s, safe="/:?&=")
        r.port
    except (ValueError, RecursionError, IndexError, TypeError, KeyError, UnicodeError):
        pass


def targets() -> list[Target]:
    return [
        Target("tomllib", _toml, ["tomllib._parser", "tomllib._re"],
               [b'[server]\nhost = "127.0.0.1"\nports = [ 8001, 8002 ]\nenabled = true\n\n[owner]\nname = "Tom"\ndob = 1979-05-27T07:32:00-08:00\n',
                b'title = "x"\n[a.b]\nc = { d = 1, e = [1.5, -2e3, inf, nan] }\nf = """\nmulti\nline"""\ng = \'lit\'\nh = 0x1F\ni = 1979-05-27\n',
                b'[[products]]\nname = "Hammer"\nsku = 738594937\n\n[[products]]\n\n[[products]]\nname = "Nail"\ncolor = "gray"\n'],
               [b"[", b"]", b"[[", b"]]", b" = ", b'"', b"'", b'"""', b"'''", b"true", b"false", b"inf", b"nan", b"0x", b"0o", b"0b", b"1979-05-27T07:32:00Z", b"07:32:00", b"{", b"}", b",", b".", b"\\u00E9", b"\\n", b"#", b"\n", b"1e3", b"+", b"-", b"_"]),
        Target("configparser", _ini, ["configparser"],
               [b"[DEFAULT]\nServerAliveInterval = 45\nCompression = yes\n\n[forge.example]\nUser = hg\n\n[topsecret.server.example]\nPort = 50022\nForwardX11 = no\n",
                b"[paths]\nhome = /Users/x\nlib = ${home}/lib\n[other]\nv = ${paths:lib}/y\n  continued line\n; comment\n# comment\nkey: value\n",
                b"[a]\nx=1\ny=${x}${x}\nz = %(x)s\n[b]\nempty =\nflag\n"],
               [b"[", b"]", b" = ", b": ", b"${", b"}", b"%(", b")s", b"\n  ", b";", b"#", b"[DEFAULT]", b"\n", b"yes", b"no", b"on", b"off", b"true", b"$$", b"%%"]),
        Target("html.parser", _html, ["html.parser", "html", "_markupbase"],
               [b'<!DOCTYPE html><html><head><title>T</title><script>var a="<b>";</script></head><body><p class="x" id=y>Hi &amp; bye &#169; &#x1F600; &notanentity;<br/><a href="/u?a=1&b=2">l</a></p><!-- c --></body></html>',
                b'<div><![CDATA[x]]><?xml version="1.0"?><b>bold<i>nest</b></i><img src=x alt="a\'b"><textarea><p>raw</p></textarea><style>p{}</style></div>',
                b"<a b='c' d=\"e\" f=g h>text</a><br><hr/></ >< a><\x00b><a/b><!doctype><!x>"],
               [b"<", b">", b"</", b"/>", b"<!--", b"-->", b"<![CDATA[", b"]]>", b"<?", b"?>", b"<!DOCTYPE", b"&amp;", b"&#169;", b"&#x1F;", b"&", b";", b"=", b'"', b"'", b"<script>", b"</script>", b"<style>", b"</style>", b"<textarea>", b"</textarea>", b"<title>", b"</title>", b"<br", b" "]),
        Target("re", _regex, ["re._parser", "re._compiler", "re._constants", "re"],
               [rb"(?P<y>\d{4})-(?P<m>\d{2})-(?P<d>\d{2})", rb"^[a-z]+(?:\s+|$)*(foo|bar)?\b[^\W\d]{2,5}?$", rb"(?i)(?:a|b)*?c+d??(?=e)(?!f)(?<=g)(?<!h)\1?",
                rb"[\x00-\x7f\u00e9\N{DIGIT ONE}]|\A\Z|(?#c)(?m:^x$)|(?x) a b # c", rb"(a)(?P=1)|\g<1>|(?P<n>x)(?P=n)|{1,3}|a{2}|a{,2}|(?>a+)|(?:a)++|a*+|a?+"],
               [rb"(", rb")", rb"(?:", rb"(?P<n>", rb"(?P=n)", rb"(?=", rb"(?!", rb"(?<=", rb"(?<!", rb"(?i)", rb"(?m)", rb"(?x)", rb"(?s)", rb"(?a)", rb"(?u)", rb"(?L)", rb"(?>", rb"[", rb"]", rb"[^", rb"\d", rb"\w", rb"\s", rb"\b", rb"\B", rb"\A", rb"\Z", rb"*", rb"+", rb"?", rb"*?", rb"+?", rb"??", rb"{2,5}", rb"{3}", rb"{,4}", rb"|", rb"^", rb"$", rb".", rb"\1", rb"\x41", rb"\u0041", rb"\N{DIGIT ONE}", rb"\\", rb"(?#c)", rb"*+", rb"++", rb"?+"]),
        Target("email", _email, ["email.parser", "email.feedparser", "email._policybase", "email.message", "email.header", "email._header_value_parser", "email.utils", "email._parseaddr", "email.headerregistry", "email.charset", "email.quoprimime", "email.base64mime", "email.encoders", "email.iterators", "email.errors"],
               [b"From: A <a@example.com>\nTo: b@example.com, \"C, D\" <c@example.org>\nSubject: =?utf-8?q?hi_there?=\nDate: Tue, 24 Sep 2026 10:00:00 +0000\nContent-Type: text/plain; charset=\"utf-8\"\nMIME-Version: 1.0\n\nbody line\n",
                b"Content-Type: multipart/mixed; boundary=\"XX\"\nSubject: m\n\n--XX\nContent-Type: text/plain\n\np1\n--XX\nContent-Type: application/octet-stream\nContent-Transfer-Encoding: base64\n\nAAAA\n--XX--\n",
                b"Received: from x (y [1.2.3.4])\n\tby z; Tue, 24 Sep 2026 10:00:00 +0000\nMessage-ID: <1@x>\nReferences: <2@x>\n <3@x>\nContent-Type: text/html; charset=us-ascii; name=\"a.html\"\nContent-Disposition: attachment; filename*=utf-8''a%20b.html\n\n<b>x</b>\n"],
               [b"From: ", b"To: ", b"Subject: ", b"Date: ", b"Content-Type: ", b"multipart/mixed", b"boundary=", b"--XX", b"--XX--", b"charset=", b"=?utf-8?q?", b"?=", b"=?utf-8?b?", b"<", b">", b"@", b",", b";", b"\n ", b"\n\t", b"\n\n", b"MIME-Version: 1.0", b"Content-Transfer-Encoding: base64", b"quoted-printable", b"filename*=", b"'", b'"', b"(comment)", b"Received: "]),
        Target("urllib.parse", _url, ["urllib.parse", "ipaddress"],
               [b"http://user:pw@example.com:8080/a/b/../c;p?x=1&y=2&y=3#frag", b"//[2001:db8::1]:443/path?q=%20%zz+plus#f", b"mailto:a@b.c?subject=hi", b"file:///C:/x/y.txt", b"HTTPS://Example.COM/%E2%82%AC/../?a=b&&c"],
               [b"http://", b"https://", b"//", b"@", b":", b"/", b"..", b"?", b"&", b"=", b"#", b"%20", b"%zz", b"+", b"[", b"]", b"::1", b"127.0.0.1", b";", b"mailto:", b"file:///", b"%E2%82%AC", b" "]),
    ]
