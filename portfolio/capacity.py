"""Bounded loopback serving and deadline-limited, read-only provider operations."""
from concurrent.futures import Future, ThreadPoolExecutor
from threading import BoundedSemaphore, Thread
from time import monotonic

from werkzeug.serving import ThreadedWSGIServer, WSGIRequestHandler


class QuietHandler(WSGIRequestHandler):
    timeout = 10
    disable_nagle_algorithm = True

    def log(self, *args, **kwargs):
        pass


class LocalServer(ThreadedWSGIServer):
    """No unbounded request thread creation or application work queue."""
    request_queue_size = 16
    daemon_threads = True

    def __init__(self, app, port=5051):
        self.handlers = BoundedSemaphore(16)
        self.workers = ThreadPoolExecutor(max_workers=16, thread_name_prefix="loopback")
        super().__init__("127.0.0.1", port, app, handler=QuietHandler)

    def process_request(self, request, client_address):
        if not self.handlers.acquire(False):
            self.shutdown_request(request)
            return
        try:
            # Admission is bounded before submit, including queued work.
            self.workers.submit(self.process_request_thread, request, client_address)
        except Exception:
            self.handlers.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.handlers.release()

    def server_close(self):
        super().server_close()
        self.workers.shutdown(wait=True)

    def handle_error(self, request, client_address):
        # Never log raw request lines, bodies or tracebacks.
        pass


class Busy(Exception):
    pass


class Capacity:
    def __init__(self, seconds=2.5):
        self.seconds = seconds
        self.slots = BoundedSemaphore(2)

    def run(self, read_only):
        deadline = monotonic() + self.seconds
        if not self.slots.acquire(False):
            raise Busy
        future = Future()

        def work():
            try:
                future.set_result(read_only(deadline))
            except Exception as error:
                future.set_exception(error)
            finally:
                # Never recycle capacity while an abandoned transport still runs.
                self.slots.release()

        try:
            Thread(target=work, daemon=True).start()
        except Exception:
            self.slots.release()
            raise
        result = future.result(timeout=max(0, deadline - monotonic()))
        if monotonic() >= deadline:
            raise TimeoutError
        return result
