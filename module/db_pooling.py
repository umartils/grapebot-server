import sqlite3
from contextlib import contextmanager
import threading

class DatabasePool:
    def __init__(self, db_file, max_connections=10):
        self.db_file = db_file
        self.pool = []
        self.lock = threading.Lock()
        self.max_connections = max_connections
        
    @contextmanager
    def get_connection(self):
        conn = None
        with self.lock:
            if self.pool:
                conn = self.pool.pop()
            elif len(self.pool) < self.max_connections:
                conn = sqlite3.connect(self.db_file, check_same_thread=False)
        
        if conn is None:
            conn = sqlite3.connect(self.db_file, check_same_thread=False)
        
        try:
            yield conn
        finally:
            with self.lock:
                if len(self.pool) < self.max_connections:
                    self.pool.append(conn)
                else:
                    conn.close()