"""Deny network attempts in the offline gate and its Python subprocesses."""

import os
import sys


_NETWORK_EVENTS = {
    "socket.connect", "socket.sendto", "socket.sendmsg", "socket.getaddrinfo",
    "socket.gethostbyname", "socket.gethostbyaddr", "socket.getnameinfo",
}


def install(log_path=None):
    def audit(event, _arguments):
        if event in _NETWORK_EVENTS:
            if log_path:
                with open(log_path, "a", encoding="utf-8") as handle:
                    handle.write(event + "\n")
            raise PermissionError("Financial RAG offline checks deny network access")

    sys.addaudithook(audit)


if __name__ == "sitecustomize":
    install(os.getenv("FINANCIAL_RAG_OFFLINE_NETWORK_LOG"))
