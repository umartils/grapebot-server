import sqlite3
import datetime

class Database:
    def __init__(self, db_file):
        self.conn = sqlite3.connect(db_file)
        self.cursor = self.conn.cursor()
        self.local_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    def init_db(self):
        # Tabel untuk metadata room
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS rooms (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                room_id TEXT NOT NULL,
                title TEXT NULL,
                created_at DATETIME,
                UNIQUE(session_id, room_id)
            )
        ''')
        
        # Tabel untuk pesan chat (tanpa kolom title)
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS chat_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                room_id TEXT NOT NULL,
                role TEXT NOT NULL,
                img_url TEXT,
                message TEXT,
                timestamp DATETIME
            )
        ''')
        
        # Index untuk performa query
        self.cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_chat_session_room 
            ON chat_history(session_id, room_id, timestamp)
        ''')
        
        self.cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_rooms_session 
            ON rooms(session_id, created_at DESC)
        ''')
        
        self.conn.commit()
    
    # === ROOM MANAGEMENT ===
    
    def create_room_if_not_exists(self, session_id, room_id):
        """Membuat room baru jika belum ada"""
        self.cursor.execute('''
            INSERT OR IGNORE INTO rooms (session_id, room_id, created_at)
            VALUES (?, ?, ?)
        ''', (session_id, room_id, self.local_time))
        self.conn.commit()
    
    def room_exists(self, session_id, room_id):
        """Cek apakah room sudah ada"""
        self.cursor.execute('''
            SELECT 1 FROM rooms
            WHERE session_id = ? AND room_id = ?
            LIMIT 1
        ''', (session_id, room_id))
        return self.cursor.fetchone() is not None
    
    def room_has_title(self, session_id, room_id):
        """Cek apakah room sudah punya title"""
        self.cursor.execute('''
            SELECT title FROM rooms
            WHERE session_id = ? AND room_id = ?
        ''', (session_id, room_id))
        result = self.cursor.fetchone()
        return result and result[0] is not None
    
    def set_room_title(self, session_id, room_id, title):
        """Set title untuk room"""
        self.cursor.execute('''
            UPDATE rooms
            SET title = ?
            WHERE session_id = ? AND room_id = ?
        ''', (title, session_id, room_id))
        self.conn.commit()
    
    def get_room_title(self, session_id, room_id):
        """Get title dari room"""
        self.cursor.execute('''
            SELECT title FROM rooms
            WHERE session_id = ? AND room_id = ?
        ''', (session_id, room_id))
        result = self.cursor.fetchone()
        return result[0] if result else None
    
    # === MESSAGE MANAGEMENT ===
    
    def save_message(self, session_id, room_id, role, message):
        """Simpan pesan ke chat history"""
        self.cursor.execute('''
            INSERT INTO chat_history (session_id, room_id, role, message, timestamp)
            VALUES (?, ?, ?, ?, ?)
        ''', (session_id, room_id, role, message, self.local_time))
        self.conn.commit()
    
    def save_img(self, session_id, room_id, role, img_url):
        """Simpan gambar ke chat history"""
        self.cursor.execute('''
            INSERT INTO chat_history (session_id, room_id, role, img_url, timestamp)
            VALUES (?, ?, ?, ?, ?)
        ''', (session_id, room_id, role, img_url, self.local_time))
        self.conn.commit()
    
    def get_history(self, session_id, room_id):
        """Get chat history untuk AI (format: [(role, message), ...])"""
        self.cursor.execute('''
            SELECT role, message 
            FROM chat_history 
            WHERE session_id = ? AND room_id = ? 
            ORDER BY timestamp ASC
        ''', (session_id, room_id))
        return self.cursor.fetchall()
    
    def get_chat_messages(self, session_id, room_id):
        """Get chat messages dengan timestamp untuk UI"""
        self.cursor.execute('''
            SELECT role, img_url, message, timestamp
            FROM chat_history
            WHERE session_id = ? AND room_id = ?
            ORDER BY timestamp ASC
        ''', (session_id, room_id))
        return self.cursor.fetchall()
    
    # === ROOM LIST ===
    
    def get_rooms(self, session_id):
        """Get daftar room dengan info lengkap"""
        self.cursor.execute('''
            SELECT 
                r.room_id,
                r.title,
                r.created_at,
                MAX(ch.timestamp) as last_message_time,
                COUNT(ch.id) as message_count,
                (SELECT message FROM chat_history 
                 WHERE room_id = r.room_id AND session_id = ? 
                 ORDER BY timestamp DESC LIMIT 1) as last_message
            FROM rooms r
            LEFT JOIN chat_history ch ON r.session_id = ch.session_id AND r.room_id = ch.room_id
            WHERE r.session_id = ?
            GROUP BY r.room_id
            ORDER BY last_message_time DESC
        ''', (session_id, session_id))
        
        return self.cursor.fetchall()
    
    # === CLEANUP ===
    
    def delete_room(self, session_id, room_id):
        """Hapus room dan semua pesannya"""
        # Hapus pesan
        self.cursor.execute('''
            DELETE FROM chat_history
            WHERE session_id = ? AND room_id = ?
        ''', (session_id, room_id))
        
        # Hapus room
        self.cursor.execute('''
            DELETE FROM rooms
            WHERE session_id = ? AND room_id = ?
        ''', (session_id, room_id))
        
        self.conn.commit()
    
    def close(self):
        """Method untuk menutup koneksi ketika sudah selesai"""
        self.conn.close()