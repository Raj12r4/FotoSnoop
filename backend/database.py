import sqlite3
import os
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(__file__), 'fotosnoop.db')

def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db_connection()
    with conn:
        conn.execute('''
            CREATE TABLE IF NOT EXISTS uploads (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                upload_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                ela_path TEXT,
                metadata TEXT,
                is_suspicious BOOLEAN,
                fake_score REAL DEFAULT 0.0
            )
        ''')
        # Migrate existing tables that lack the fake_score column
        try:
            conn.execute('SELECT fake_score FROM uploads LIMIT 1')
        except sqlite3.OperationalError:
            conn.execute('ALTER TABLE uploads ADD COLUMN fake_score REAL DEFAULT 0.0')
    conn.close()

def save_upload(filename, ela_path, metadata_str, is_suspicious, fake_score=0.0):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO uploads (filename, ela_path, metadata, is_suspicious, fake_score)
        VALUES (?, ?, ?, ?, ?)
    ''', (filename, ela_path, metadata_str, is_suspicious, fake_score))
    conn.commit()
    upload_id = cursor.lastrowid
    conn.close()
    return upload_id

def get_all_uploads():
    conn = get_db_connection()
    uploads = conn.execute('SELECT * FROM uploads ORDER BY upload_time DESC').fetchall()
    conn.close()
    return [dict(row) for row in uploads]

def get_upload(upload_id):
    conn = get_db_connection()
    upload = conn.execute('SELECT * FROM uploads WHERE id = ?', (upload_id,)).fetchone()
    conn.close()
    return dict(upload) if upload else None
