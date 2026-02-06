import sqlite3
import datetime

class Database:
    def __init__(self, db_file):
        self.conn = sqlite3.connect(db_file)
        self.cursor = self.conn.cursor()
    
    def init_db(self):
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS chat_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                room_id TEXT NOT NULL,
                role TEXT NOT NULL,
                message TEXT NOT NULL,
                timestamp DATETIME
            )
        ''')
        self.conn.commit()
    
    def get_history(self, session_id, room_id):
        self.cursor.execute(
            "SELECT role, message FROM chat_history WHERE session_id = ? AND room_id = ? ORDER BY timestamp ASC", 
            (session_id, room_id)
        )
        history = self.cursor.fetchall()
        # JANGAN tutup koneksi di sini!
        return history

    def save_message(self, session_id, room_id, role, message):
        local_timestamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        self.cursor.execute('''
            INSERT INTO chat_history (session_id, room_id, role, message, timestamp)
            VALUES (?, ?, ?, ?, ?)
        ''', (session_id, room_id, role, message, local_timestamp))
        self.conn.commit()
        # JANGAN tutup koneksi di sini!

    def get_rooms(self, session_id):
        self.cursor.execute('''
            SELECT 
                room_id,
                MAX(timestamp) as last_message_time,
                COUNT(*) as message_count,
                (SELECT message FROM chat_history 
                 WHERE room_id = ch.room_id AND session_id = ? 
                 ORDER BY timestamp DESC LIMIT 1) as last_message
            FROM chat_history ch
            WHERE session_id = ?
            GROUP BY room_id
            ORDER BY last_message_time DESC
        ''', (session_id, session_id))
        
        rooms = self.cursor.fetchall()
        return rooms
    
    def get_chat_messages(self, session_id, room_id):
        self.cursor.execute('''
            SELECT role, message, timestamp
            FROM chat_history
            WHERE session_id = ? AND room_id = ?
            ORDER BY timestamp ASC
        ''', (session_id, room_id))
        
        messages = self.cursor.fetchall()
        return messages
    
    def close(self):
        """Method untuk menutup koneksi ketika sudah selesai"""
        self.conn.close()