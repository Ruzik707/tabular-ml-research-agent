"""Минимальный клиент PostgreSQL на стандартной библиотеке.

В утверждённом requirements.txt нет драйвера Postgres (psycopg/psycopg2/sqlalchemy), а ставить пакеты
из кода запрещено. Поэтому — свой клиент протокола v3: авторизация trust / cleartext / md5 / SCRAM-SHA-256,
необязательный SSL, простые запросы и выгрузка таблиц через COPY ... TO STDOUT (CSV) — быстро и без
разбора типов строк по одной. Если драйвер всё же установлен, agent_db использует его.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import socket
import ssl
import struct


class PGError(RuntimeError):
    pass


def _cstr(value: str) -> bytes:
    return value.encode("utf-8") + b"\x00"


class PGConnection:
    def __init__(self, host: str = "localhost", port: int = 5432, user: str = "postgres", password: str = "",
                 dbname: str | None = None, sslmode: str = "prefer", timeout: float = 60.0,
                 application_name: str = "automl_agent"):
        self.user = user
        self.password = password or ""
        self.dbname = dbname or user
        self.params: dict[str, str] = {}
        self.sock = socket.create_connection((host, int(port)), timeout=timeout)
        self.sock.settimeout(timeout)
        self._buf = b""
        if sslmode in {"require", "prefer", "allow", "verify-ca", "verify-full"} and not str(host).startswith("/"):
            self._try_ssl(host, required=sslmode in {"require", "verify-ca", "verify-full"},
                          verify=sslmode in {"verify-ca", "verify-full"})
        self._startup(application_name)

    # ---------- низкий уровень ----------
    def _try_ssl(self, host: str, required: bool, verify: bool) -> None:
        self.sock.sendall(struct.pack("!ii", 8, 80877103))
        answer = self._recv_exact(1)
        if answer == b"S":
            ctx = ssl.create_default_context()
            if not verify:
                ctx.check_hostname = False
                ctx.verify_mode = ssl.CERT_NONE
            self.sock = ctx.wrap_socket(self.sock, server_hostname=host)
        elif required:
            raise PGError("сервер не поддерживает SSL, а sslmode его требует")

    def _recv_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self.sock.recv(max(65536, n - len(self._buf)))
            if not chunk:
                raise PGError("соединение с PostgreSQL закрыто сервером")
            self._buf += chunk
        out, self._buf = self._buf[:n], self._buf[n:]
        return out

    def _read_message(self) -> tuple[bytes, bytes]:
        header = self._recv_exact(5)
        kind = header[:1]
        (length,) = struct.unpack("!i", header[1:])
        return kind, self._recv_exact(length - 4)

    def _send(self, kind: bytes, payload: bytes = b"") -> None:
        self.sock.sendall(kind + struct.pack("!i", len(payload) + 4) + payload)

    @staticmethod
    def _error_text(payload: bytes) -> str:
        fields = {}
        for part in payload.split(b"\x00"):
            if part:
                fields[part[:1].decode()] = part[1:].decode("utf-8", "replace")
        return f"{fields.get('S', 'ERROR')} {fields.get('C', '')}: {fields.get('M', '')}".strip()

    # ---------- подключение и авторизация ----------
    def _startup(self, application_name: str) -> None:
        body = struct.pack("!i", 196608)
        for key, value in (("user", self.user), ("database", self.dbname), ("client_encoding", "UTF8"),
                           ("application_name", application_name)):
            body += _cstr(key) + _cstr(value)
        body += b"\x00"
        self.sock.sendall(struct.pack("!i", len(body) + 4) + body)
        scram = None
        while True:
            kind, payload = self._read_message()
            if kind == b"E":
                raise PGError(self._error_text(payload))
            if kind == b"R":
                (code,) = struct.unpack("!i", payload[:4])
                if code == 0:
                    continue
                if code == 3:  # cleartext
                    self._send(b"p", _cstr(self.password))
                elif code == 5:  # md5
                    salt = payload[4:8]
                    inner = hashlib.md5((self.password + self.user).encode()).hexdigest()
                    digest = "md5" + hashlib.md5(inner.encode() + salt).hexdigest()
                    self._send(b"p", _cstr(digest))
                elif code == 10:  # SASL
                    mechanisms = [m.decode() for m in payload[4:].split(b"\x00") if m]
                    if "SCRAM-SHA-256" not in mechanisms:
                        raise PGError(f"неподдерживаемые SASL-механизмы: {mechanisms}")
                    scram = _Scram(self.password)
                    first = scram.client_first().encode()
                    self._send(b"p", _cstr("SCRAM-SHA-256") + struct.pack("!i", len(first)) + first)
                elif code == 11:  # SASL continue
                    self._send(b"p", scram.client_final(payload[4:].decode()).encode())
                elif code == 12:  # SASL final
                    scram.verify(payload[4:].decode())
                else:
                    raise PGError(f"неподдерживаемый способ авторизации PostgreSQL (код {code})")
            elif kind == b"S":
                key, value = payload.split(b"\x00")[:2]
                self.params[key.decode()] = value.decode()
            elif kind == b"Z":
                return

    # ---------- запросы ----------
    def query(self, sql: str) -> tuple[list[str], list[tuple]]:
        """Простой запрос: (имена колонок, строки как кортежи строк/None). Для небольших ответов."""
        self._send(b"Q", _cstr(sql))
        columns: list[str] = []
        rows: list[tuple] = []
        error = None
        while True:
            kind, payload = self._read_message()
            if kind == b"T":
                (n,) = struct.unpack("!h", payload[:2])
                pos, columns = 2, []
                for _ in range(n):
                    end = payload.index(b"\x00", pos)
                    columns.append(payload[pos:end].decode())
                    pos = end + 1 + 18
            elif kind == b"D":
                (n,) = struct.unpack("!h", payload[:2])
                pos, row = 2, []
                for _ in range(n):
                    (size,) = struct.unpack("!i", payload[pos:pos + 4])
                    pos += 4
                    if size < 0:
                        row.append(None)
                    else:
                        row.append(payload[pos:pos + size].decode("utf-8", "replace"))
                        pos += size
                rows.append(tuple(row))
            elif kind == b"E":
                error = self._error_text(payload)
            elif kind == b"H":  # COPY в простом запросе не ждём
                raise PGError("используйте copy_to_file для COPY")
            elif kind == b"Z":
                if error:
                    raise PGError(error)
                return columns, rows

    def copy_to_file(self, sql: str, path: str) -> int:
        """COPY (...) TO STDOUT: поток байт прямо в файл. Возвращает размер в байтах."""
        self._send(b"Q", _cstr(sql))
        written, error = 0, None
        with open(path, "wb") as out:
            while True:
                kind, payload = self._read_message()
                if kind == b"d":
                    out.write(payload)
                    written += len(payload)
                elif kind == b"E":
                    error = self._error_text(payload)
                elif kind == b"Z":
                    if error:
                        raise PGError(error)
                    return written

    def close(self) -> None:
        try:
            self._send(b"X")
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class _Scram:
    """SCRAM-SHA-256 (RFC 5802/7677) без channel binding."""

    def __init__(self, password: str):
        self.password = password
        self.nonce = base64.b64encode(os.urandom(18)).decode()
        self.first_bare = f"n=,r={self.nonce}"

    def client_first(self) -> str:
        return "n,," + self.first_bare

    def client_final(self, server_first: str) -> str:
        fields = dict(item.split("=", 1) for item in server_first.split(","))
        if not fields["r"].startswith(self.nonce):
            raise PGError("SCRAM: неверный nonce сервера")
        salt = base64.b64decode(fields["s"])
        iterations = int(fields["i"])
        salted = hashlib.pbkdf2_hmac("sha256", self.password.encode("utf-8"), salt, iterations)
        client_key = hmac.new(salted, b"Client Key", hashlib.sha256).digest()
        stored_key = hashlib.sha256(client_key).digest()
        without_proof = f"c=biws,r={fields['r']}"
        auth_message = f"{self.first_bare},{server_first},{without_proof}".encode()
        signature = hmac.new(stored_key, auth_message, hashlib.sha256).digest()
        proof = bytes(a ^ b for a, b in zip(client_key, signature))
        server_key = hmac.new(salted, b"Server Key", hashlib.sha256).digest()
        self.expected = base64.b64encode(hmac.new(server_key, auth_message, hashlib.sha256).digest()).decode()
        return f"{without_proof},p={base64.b64encode(proof).decode()}"

    def verify(self, server_final: str) -> None:
        fields = dict(item.split("=", 1) for item in server_final.split(","))
        if fields.get("v") != self.expected:
            raise PGError("SCRAM: подпись сервера не совпала")
